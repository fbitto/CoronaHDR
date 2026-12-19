# CoronaHDR

CoronaHDR is a desktop application for creating linear HDR masters from bracketed total-solar-eclipse photographs. It supports scientific and aesthetic stacking, optional persistent hot-pixel detection, and an image preview with stretch, crop and quick AEL-based corona filters.

**[Quick manual (PDF, 6 pages)](docs/CoronaHDR-manual.pdf)** · **[Download the illustrated guide (ZIP)](docs/CoronaHDR-illustrated-guide.zip)**

**Start here** · [Desktop tutorial](#desktop-tutorial) · [Which frames should I include?](#review-frame-alignment) · [What does this warning mean?](#warnings-and-decisions) · [If processing stops](#if-processing-stops)

> This README follows `main`. The latest [FFT alignment diagnostics](#reading-the-fft-peak-and-replay), [manual frame selection](#review-frame-alignment) and [performance and storage improvements](#measuring-speed-and-memory) are available from source. The v0.3.0 downloads and illustrated guide predate these updates.

**Author:** Francisco Bitto

**Contributor:** OpenAI Codex assisted with implementation, testing, documentation and release preparation.

CoronaHDR was developed using [Agentic Eclipse Library (AEL)](https://github.com/PeterWar/Agentic-Eclipse-Library) by Pere Guerra Serra.

> **Recommended workflow:** For eclipse calibration, stacking and coronal filtering, use [Agentic Eclipse Library](https://github.com/PeterWar/Agentic-Eclipse-Library). It provides a broader agent-guided workflow. CoronaHDR is an alternative desktop stacking tool and its AEL filter preview is a quick approximation. For further visual processing of a linear master, try Francisco Bitto’s [Eclipse Image Processor](https://github.com/fbitto/Eclipse-Image-Processor).

![CoronaHDR workspace showing an eclipse image, preview adjustments and crop controls](docs/images/main-workspace.png)

## Recent source improvements

- Colour FFT spectra, cross-spectrum phase and a correlation heatmap explain the measured X and Y displacement during alignment. The diagnostics are also available in saved HTML replays.
- Rejected frames with measured geometry can be selected after a quality warning. Manual choices appear in the alignment reports.
- Performance reports record by default. Adaptive worker budgets, cached registration and matching views, and sparse defect corrections reduce unnecessary processing and disk traffic.
- Preview rendering progress appears in the bottom status bar. Tooltips explain controls and frame-review measurements.

## Desktop downloads

Download the Windows x64 ZIP or portable EXE, or the Apple Silicon DMG, from [GitHub Releases](https://github.com/fbitto/CoronaHDR/releases). All include Python and the application dependencies. Compare the download with SHA256SUMS.txt before use. The Windows launcher is unsigned. The macOS app has an ad hoc signature and has not been notarized by Apple. Your operating system may block it.

On macOS 14 or newer, open the disk image and drag CoronaHDR to Applications. Use the source installation below if your security policy requires it. On Windows, extract the ZIP once and run `CoronaHDR/CoronaHDR.exe` for faster repeated startup. Keep the adjacent runtime folder intact. Alternatively, launch the single portable EXE from a local drive with room for temporary extraction.

## Requirements and installation

- Target platforms are Windows x64 and macOS 14 or newer on Apple Silicon. Intel Macs and Linux are outside the target matrix.
- For source installations, use Python **3.14.8** and [uv](https://docs.astral.sh/uv/getting-started/installation/). Temporary processing can require tens or hundreds of GB; an external drive is recommended.
- Automatic folder processing supports CR2, CR3, NEF, NRW and ARW files from one acquisition. A file extension alone does not guarantee successful calibration or alignment.
- Processing will not start if a lights or calibration folder contains subfolders, links or other files. Place the original RAW images directly in each input folder. Finder’s `.DS_Store` is ignored.
- Use one camera body per acquisition. If every body serial is unavailable, CoronaHDR checks the remaining camera identification metadata, assigns an unverified acquisition ID and records a warning. This ID cannot establish that the files came from the same physical body. The usual exposure and calibration checks still apply.

For a source installation, clone the repository and open a terminal in its folder. Run the following commands.

```bash
uv sync --locked --python 3.14.8
uv run --locked coronahdr
```

For a Windows build, install uv 0.13.15 or newer and the .NET Framework 4.x x64 compiler. Run these commands from PowerShell in the repository with an empty build destination.

~~~powershell
.\build-windows.ps1 -OutputDirectory dist\release
uv run --locked python build-portable.py dist\release
~~~

Distribute the whole dist\release\CoronaHDR folder or the self-extracting dist\release\CoronaHDR.exe. The latter needs space in the Windows temporary directory for the extracted runtime. Windows copies legacy job results into the destination, so allow space for a second copy.

The release workflow also prepares a Windows ZIP. When available, extract the whole archive once and launch `CoronaHDR/CoronaHDR.exe` from the extracted folder for faster repeated startup. Keep the adjacent runtime directory intact. Use a fresh directory when upgrading.

If you do not already have Python 3.14.8, follow the [uv Python installation instructions](https://docs.astral.sh/uv/guides/install-python/). For command-line help, run `uv run --locked coronahdr --help`.

## Real-world testing

These results come from three **aesthetic HDR** runs. Each recovered frame passed additional alignment checks and is included in the integrated total.

| Tested RAW sequence | Integrated | Recovered |
|---|---:|---:|
| 26-frame NEF sequence | 26/26 | 7 |
| 63-frame CR3 sequence | 63/63 | 32 |
| 9-frame ARW sequence | 9/9 | 0 |

The nine-frame run shows why a rotation fallback can still produce a usable frame. Four frames kept their original translations on the first pass. The stack pass accepted rotation for one of those four. The other three kept their translations, and all nine frames contributed to the master. Check fine coronal detail for smearing in [Review frame alignment](#review-frame-alignment).

The importer also supports CR2 and NRW. These runs cover only the three sequences listed above. Results can vary with acquisition conditions, framing and exposure overlap.

**Planning disk space.** The nine-frame job used about 16 GB of temporary storage before cleanup. The 63-frame run before the latest sparse-preparation improvements peaked at approximately 186 GiB of temporary job data, including an estimated 76.38 GiB for defect-handled preparation. The newer format shares the original prepared images and stores small pixel corrections. The measured storage savings are described in [performance benchmarks](#performance-benchmarks). Allow extra space for integration, exports and any jobs you keep for reuse. See [Resume and cleanup](#resume-and-cleanup).

## Desktop tutorial

This guide follows the current source checkout. Older downloads may have fewer controls. Hover over a control, menu option or table heading for help.

[First stack](#your-first-stack) · [Folder options](#folder-options) · [FFT replay](#reading-the-fft-peak-and-replay) · [Rotation passes](#the-three-rotation-passes) · [Processing dialogs](#processing-dialogs) · [Frame selection](#review-frame-alignment) · [Log help](#reading-the-log) · [Preview and export](#preview-and-export) · [Resume and cleanup](#resume-and-cleanup) · [Command line](#command-line-reference)

### Your first stack

1. Put the original bracketed exposures from one camera in a **Lights** folder. Keep other files and subfolders out. Connect a drive with enough free space for the prepared frames.
2. Open **New stack…**. Choose **Lights** and any matching calibration folders. Leave unavailable calibration roles empty.
3. Choose an existing **Temporary files folder**. Check **Output folder** and enter a descriptive base name such as `Eclipse_baseline`.
4. New desktop stacks start with **Aesthetic**, **FITS only**, **AEL-style visual** and [three rotation passes](#the-three-rotation-passes). **Detect persistent hot pixels** and **Prominence highlight recovery** start checked. Bias fallback and intermediate exports start unchecked. **Lunar margin** starts at **0 px**. No previous folder paths or file prefix are carried over.
5. Click **Process folders**. In **Review frame alignment**, visual alignment checks **Accepted** and **Recoverable** frames by default. Review the reasons before changing the selection. If offered a crop, keep the current or saved canvas to see the full extent of the data.
6. Wait for **Completed**. Read the final frame and coverage counts in **View log**. Inspect the limb at **100%** and the full field at **Fit**. Use **Open result folder** to find the linear master. Use **Save stretched image…** for a separate, display-ready copy.

Already have a FITS or TIFF master? Choose **Open HDR…** and go directly to [Preview and export](#preview-and-export). Loading a master does not start a new stack. Any previous job log stays on screen. To load the matching log as well, use **New stack… → Load settings…** with the JSON beside that master.

### Folder options

**New stack… → Process image folders** sets up one acquisition. Use **Choose…** to select each folder. **Clear** removes a selection without deleting files. Keep each role in a separate folder. A typical layout looks like this.

```text
Eclipse/
  Lights/             original exposures only
  Bias/               optional
  Darks/              optional
  Flats/              optional
  Dark-Flats/         optional
  Temporary/          create this folder before selecting it
  HDR_output/         final files
```

Input folders must contain only supported RAW files directly inside them. A subfolder, link, JPEG, TIFF, settings file or other unrelated item blocks processing. Finder’s `.DS_Store` is ignored. If a folder contains mixed material, create a clean input folder with copies of the intended RAWs. Preserve the originals.

| Input | What to select and why |
|---|---|
| **Lights** | Totality exposures from the same camera body, ISO, aperture and focal length. Shutter times can vary. Short exposures preserve bright regions and long exposures can record faint outer structure. Include frames with a measurable lunar edge and overlapping coronal detail. |
| **Bias** | Short covered exposures at the same ISO. These estimate the detector offset, also called the pedestal. |
| **Dark** | Covered exposures matched to the lights and, if Dark Flat is empty, the flats. Exact exposure matches are preferred. If none exists, the desktop suggests the nearest compatible exposure and asks which master to use. Automatic scaling is disabled. |
| **Flat** | Evenly illuminated frames taken with the same optics, aperture, focal length and focus. They help correct vignetting and pixel response. |
| **Dark Flat** | Optional separate covered frames for the flats’ exposure and temperature. Leave this empty to reuse the Dark folder for flat correction. |

Dark matching uses measured or explicitly declared temperature. If the RAW metadata lacks it, the desktop can record your confirmation of matching temperature conditions. Approximate exposure selection is recorded in the calibration report and can leave residual or excess thermal correction. Keep illuminated flats, covered darks and bias frames in their respective roles.

| Storage and output | Effect |
|---|---|
| **Load settings…** | Open a saved `*_settings.json` to restore the form and inspect available outputs and logs. Review paths, especially after changing computers. Loading settings does not start the worker or guarantee reuse of cached work. |
| **Temporary files folder** | Starts blank. Choose a persistent, writable folder outside the inputs and output. New jobs appear in `CoronaHDR Jobs`. Older hidden jobs remain available through Resume and Cleanup. Allow tens or hundreds of GB for large jobs. Keep it connected for resume, masks, diagnostics and seam inspection. |
| **Output folder** | Defaults to `HDR_output` beside Lights. Holds named masters, settings, the job log and [alignment reports](#offline-alignment-reports). Use a separate location from temporary files. |
| **Output file base name** | Enter a prefix without a path or extension. Blank uses `CoronaHDR`. For example, `Eclipse` with Both and TIFF produces `Eclipse_scientific.tiff`, `Eclipse_aesthetic.tiff`, `Eclipse_settings.json` and `Eclipse_both.log`. |
| **Final image format** | **FITS only** (default) for astronomy tools, **TIFF only** for compatible image editors, or **FITS and TIFF** for both. Each is a linear master. The choice does not limit internal processing files. |

| Processing option | How to choose |
|---|---|
| **Lunar margin** | Defaults to **0 px** for every camera, following the fitted edge. Adjust by −4 to +4 native pixels. Positive values exclude more near the limb. Negative values retain more limb detail and risk bright edge artifacts. Changing Lights preserves your choice. Loading saved settings restores the recorded value. |
| **Conservative** | Align by shifts only. Selecting Scientific switches to this automatically. Returning to Aesthetic or Both restores your visual choices. |
| **AEL-style visual** | Desktop default. Refine conservative shifts with verified rotation for aesthetic output. It does not correct lens distortion or independently validate the full alignment graph. Select Aesthetic or Both. With Both, scientific alignment remains conservative. |
| **Prominence highlight recovery** | Enabled by default for new aesthetic stacks. Writes a separate visual estimate, change mask and source CSV if small red-clipped seams are detected. The normal preview and original master stay unchanged. |
| **Detect persistent hot pixels** | Enabled by default. Look for isolated outliers recurring at fixed sensor coordinates. Confirmation needs at least three detections, 60% recurrence within an exposure group and at least 8 pixels of measured scene motion. Scientific excludes confirmed samples. Aesthetic can interpolate eligible ones. The app can reuse unaffected prepared pixels and masks and store only the corrections. A single frame at each shutter speed cannot establish recurrence. |
| **Aesthetic** | Match exposure and background empirically, then blend with smooth transitions. Useful for visual processing. Matching can change broad brightness gradients and color. |
| **Scientific** | Use standard weighted integration with strict relative brightness checks. Incompatible frames can be rejected after selection. Values represent relative camera response. Absolute calibration and a measured noise model are outside this mode. |
| **Both** | Prepare once, then build scientific and aesthetic masters separately, in that order. Each can have its own frame selection. Allow extra time and storage. The final preview and lunar overlay show the aesthetic result. |
| **Save calibrated** | Save detector samples after available calibration corrections, before demosaicing. Useful for investigating detector artifacts. |
| **Save debayered** | Save linear camera RGB before alignment. Use it to compare color and sharpness between frames. |
| **Save registered** | Save accepted frames on the HDR canvas before HDR exposure division and empirical matching. Compare the same coronal feature across exposures to check alignment. |
| **Use bias instead of missing darks and dark-flats** | Available with Bias selected and both dark roles empty. Subtracts the pedestal once. Thermal signal and hot pixels can remain. |

The three **Save** options write intermediate float32 TIFFs and masks in temporary storage. Enable only the stages you intend to inspect. **Cancel** closes the setup dialog. **Process folders** validates paths and starts the worker. A validation message at the bottom of the form means the job has not started.

### Choose the reference

Leave **Choose from ranked reference frames after preparation** off to use the usual median-exposure frame. To compare candidates, enable it under **Alignment**, then click **Process folders**. The app pauses after preparing the images. The left menu starts with the highest score. The right menu starts with the automatic frame, or the runner-up if Auto already ranks first. **Show all** expands the shortlist beyond five eligible frames. Hover over a candidate for its filename, exposure and score. Zoom and pan together, then click **Use left frame**. Only the left selection sets the reference. **Cancel** stops the attempt and keeps the prepared images.

The score is a visual guide out of 100. When the Moon can be located across multiple exposure groups, 25% comes from agreement with other shutter times. The app samples masked coronal structure around the Moon and gives extra weight to the weakest match. This helps identify a candidate that could lose a bracket. The remaining 75% comes from image quality. With one shutter time or missing geometry, the app uses image quality alone.

Image quality combines noise-adjusted detail (30%), usable corona (25%), exposure near the middle of the bracket (20%), shared coverage (15%) and lunar fit (10%). The usable score considers both the inner band from 1.05 to 1.3 lunar radii and the wider field out to three radii. A bright outer corona can hide clipping near the limb. Check the inner coverage and the thumbnails before choosing.

Scores compare frames within this acquisition. The highest score cannot guarantee the most integrations or the sharpest final stack. **Resume** keeps your chosen reference. To try another, start a new stack with the same input and temporary folders, enable the picker and use a new output name. The app can reuse verified detector preparation while recalculating alignment, selection and cropping.

For example, in the 26-frame test, frame 24 ranked highest on image quality alone. It qualified 24 of 26 frames and lost the 1/2000 s bracket. Automatic frame 4 integrated all 26. Start with **Auto** and compare the included exposures before choosing an alternative master.

### Watch coronal alignment

Follow the highlighted step above the preview. Counts change as the app checks each frame. A recovered frame can also be rotated, so the two counts can overlap. **View master** returns to the finished image. **Alignment report** opens the saved replay.

#### Reading the FFT peak and replay

During fresh conservative registration the main image viewport shows each solved pair. Drag the **FFT peak** sideways to rotate it. Height shows masked correlation around the best grid shift. The orange moving frame slides over the cyan parent. Similar brightness appears gray. The replay animates the measured translation, while the FFT computes the shift scores together. Separate log stretches and masks can leave colour differences even with good alignment.

![CoronaHDR alignment viewer with FFT surface, two colour FFT spectra, wrapped cross-spectrum phase, correlation lag map and the orange and cyan eclipse overlay](docs/images/alignment-fft-spectra.png)

*Recorded alignment pair 19 → 12 in the current desktop viewer. The correlation peak is 0.99783.*

The middle panels explain how the coarse displacement is measured.

| Panel | How to read it |
|---|---|
| **Moving / Parent spectrum** | Centred FFT magnitude heatmaps with one shared logarithmic colour scale. Bright areas represent strong spatial-frequency content. Similar spectral structure helps explain the available matching signal. |
| **Cross-spectrum phase** | Wrapped phase difference from −π to +π in consecutive central frequency bins. A translation produces a phase ramp. The coloured bands illustrate that ramp. |
| **Masked correlation · lag** | Measured correlation versus possible translations. The marker at (0, 0) shows zero displacement. The arrow points to the best grid shift. Registration uses this measured masked correlation. |

In the screenshot, the peak lies at **(+35, +196) bins**. Each bin represents four native pixels, giving ΔX = 35 × 4 = **+140 px** and ΔY = 196 × 4 = **+784 px**. The subpixel refinement and the combined path to the reference produce the following readouts.

| Replay readout | X (px) | Y (px) |
|---|---:|---:|
| FFT | +140.00 | +784.00 |
| Refined | +141.23 | +784.40 |
| Total | +53.76 | +46.53 |

The total includes the measured path 19 → 12 → 5 → 2 → 8 → 1 → 24. Positive X goes right and positive Y goes down. The replay shows shift registration before the separate rotation solver.

An earlier replay illustrates the overlay before and after the shift. Frame 18 moves into place against frame 1. Watch the orange and cyan edges converge as the slider moves from left to right. The white dot stays fixed because the plot describes the measured match.

| Before applying the shift | After applying the refined shift |
|---|---|
| ![FFT surface and separated orange and cyan eclipse images](docs/images/alignment-0.png) | ![Same FFT peak with the two eclipse images aligned](docs/images/alignment-50.png) |

Use **Pause** or drag the slider to inspect a shift. Select an earlier pair to stop following incoming matches, then enable **Follow latest** to resume. Older replay records retain the original two-panel view. These matches precede final frame selection and radiometric checks.

The HDR replaces the replay in the same viewport when ready. **Show alignment replay** returns to the pairs. To replay a retained job later, choose **More → Replay saved frame alignment…** and select its `alignment` directory beside `job.json`. These small diagnostics are kept in temporary storage. Reusing saved geometry or running the separate AEL rotation solver does not generate a new conservative FFT replay.

### Offline alignment reports

The desktop writes two files beside the master. Both survive temporary job cleanup. For **Both**, choose the master in the HTML page or filter the CSV by `mode`.

- **`Eclipse_alignment.html`** opens in a browser without a server or internet connection. Drag the FFT surface, scroll to zoom, examine the colour magnitude and phase diagnostics when available, then play or scrub the orange and cyan overlay. Select a chart point or table row to inspect the measured shift, rotation passes, fallback reason and final matrix. An older job without stored FFT measurements can still provide a frame table.
- **`Eclipse_alignment.csv`** contains one row per input per mode, including exclusions and rejections. Import it as UTF-8. Frame indices start at zero. Blank measurements are unavailable. A translation fallback has a measured shift and zero applied rotation.

**Reading the numbers.** The FFT compares a pair. Initial X and Y include the entire path to the reference. Final `x_px` and `y_px` measure the displacement of the original image center in native pixels before cropping. Positive X goes right, positive Y goes down and positive `angle_deg` turns clockwise. The final `matrix_yx` maps source coordinates in [y, x, 1] order to the reference. The applied pass reflects any later rollback for limb coverage. Raw verification diagnostics retain their solver conventions.

**Initial translation** and **Final alignment** compare the orange frame with the same cyan reference using the stored transforms. A fallback keeps the initial translation when rotation cannot be verified. For a limb gap the app can also restore a previous whole-frame pose, including the original translation, if it avoids creating another enclosed gap. Check **Coverage and processing warnings** for remaining gaps. Inspect small changes in the full-resolution master because these previews use reduced images.

Review the filenames, warnings and embedded thumbnails before sharing a report. If saving a report fails, check the log and available space. The completed master remains available.

### Processing dialogs

The status bar names the current step. If it says **Waiting for…**, check for a dialog, including behind other windows. In **Review processing decision**, choose an option from the list and click **OK**. **Cancel** on a worker decision stops that attempt. To keep the current settings and continue, choose the corresponding **Keep** option.

| Prompt | What to do |
|---|---|
| **Nearby calibration folders** | Check each suggested folder. A single match may already be selected. **Keep current selection** preserves that role. **Use selected folders** applies your choices. **Skip** keeps the form unchanged. Folder names alone do not establish compatibility. |
| **Saved work found** | **Resume saved work** continues a matching unfinished job. **Start a new job** prepares a separate attempt. Use a fresh base name if the earlier settings or outputs already exist. |
| **Reuse verified preparation** | When the same light and calibration originals are verified from a completed job, the desktop can reuse its prepared frames and saved dark exposure and temperature decisions. Choose **Rebuild calibration and preparation** to repeat those decisions and regenerate the frames. Registration and frame selection run again. |
| **Output file already exists** | Enter a different base name or cancel and change the output location. This also protects existing settings and log files. |
| **Body serial unavailable** | Lights alone can proceed with a warning when all serials are missing and the remaining camera identification metadata matches. With calibration files, choose **Confirm same camera** only if every light and calibration frame came from the same physical body. Otherwise choose **Stop**. Without interactive confirmation, use an explicit recipe with verified metadata. |
| **Some frames exceed the shift limit** | Choose **Search larger shifts** if the camera moved but the frames still overlap. Quality checks remain active and the common field may shrink. **Keep current registrations** proceeds with the original search result. |
| **Saved registration excluded frames** | On eligible resumed jobs, **Retry registration with larger shifts** reuses cached preparation. **Keep saved registration** preserves the previous solution. Wider searches address displacement, not inconsistent exposure or clouds. |
| **Review frame alignment** | Follow the [selection guide](#review-frame-alignment). In Both mode, read the current stage before changing checkboxes. A saved visual review can be reused without prompting again. Start a fresh job to change the selection. |
| **Continue with accepted frames** | Some frames failed registration or radiometric checks during integration. Review `registration.json` and the remaining exposures. Continue if enough usable brackets remain. Cancel to investigate while retaining preparation files. |
| **Crop to shared field** | The dialog gives the common detector footprint in pixels. Crop for a smaller field with overlapping detector coverage, or choose **Keep current canvas** / **Keep saved canvas** for wider framing. Neither choice fills lunar masks or saturated gaps. With matching selections, Both can reuse the scientific crop decision. |

### Review frame alignment

**Use the checkboxes in the first column.** Highlighting a row does not change inclusion. Hover over a cell to read its full value and explanation. The reference defines the coordinates for alignment. Automatic preparation chooses a frame near the middle of the exposure sequence sorted by shutter time. The reference stays fixed. For a multi-frame stack, retain at least two selected frames with measured alignment, including the reference. **OK** submits your choices. **Cancel** stops this attempt.

#### Frame selection before rotation

| Status | Initial selection | Meaning |
|---|---|---|
| **Accepted** | Checked | Passed preparation. Clear the box to omit a suspect non-reference frame. Check for haze, smear or a sudden brightness change before doing so. |
| **Recoverable** | Checked for visual rotation, unchecked for shift-only alignment | A frame failed the original brightness check but passed additional geometry and brightness tests. It can contribute to the aesthetic stack only. |
| **Rejected** | Unchecked if measured geometry exists; otherwise unavailable | A preparation check failed. A frame with a measured candidate translation may be selected after an explicit warning. User overrides are marked in the alignment report. Scientific output with manual overrides is experimental. |

![Frame review table with accepted and recoverable exposures selected, and a rejected 1/2000-second exposure offering a manual override](docs/images/frame-selection.png)

*The current frame-review dialog reopened with recorded measurements. The unchecked 1/2000 s exposure exceeded the 0.5-pixel independent-path disagreement limit. Selecting it and pressing **OK** opens the **Include rejected frames?** warning.*

An override can introduce blur, visible seams or inconsistent radiometry. Inspect the final alignment report and compare coronal detail with a stack using the qualified selection. If empirical matching fails on an explicitly included rejected frame, the aesthetic pipeline can retain its original exposure-normalized camera response and records that fallback.

**File** identifies the original. **Exposure** shows the nearest nominal shutter speed. Compare similar exposures before dropping the only frame in a bracket. **Correlation** measures the registration fit. A high correlation alone cannot establish compatible brightness. A dash means no valid measurement was available.

**Median error** and **Regional error** show disagreement with the reference **before aesthetic correction**. The first summarizes overall disagreement and the second shows the worst region. An accepted frame can receive an advisory at 8% or more. Check for haze or inconsistent exposure. The strict limits are 15% overall and 20% regionally. If direct overlap is insufficient, preparation can check each link in the alignment path instead. A blank measurement does not mean zero error.

**Criteria or reason** explains the outcome. For recovery, CoronaHDR checks agreement between two registration paths (normally within 0.5 native pixel), then fits a brightness gain and background adjustment. It tests the result on image blocks held out of the fit. The worst color channel must stay within 15% overall and 20% in every quadrant. Look for **matched** and **worst region** in this column. The original error columns do not change.

**Off-center eclipses.** CoronaHDR centers the four quadrants on the Moon in the reference frame when its center is available. In the 63-frame test, dividing the image at the sensor midpoint left too little corona in some quadrants to judge the match. Centering the check on the Moon lets the app evaluate all four sides of the corona with the same error limits.

> **Worked example.** Suppose a frame shows 23% median and 25% regional error. Its reason says `Passed held-out aesthetic checks (matched 5.0%, worst region 8.0%)`. The 23% and 25% describe the original mismatch. The 5% and 8% describe the corrected comparison. If the row is **Recoverable**, you can test it in an aesthetic stack. It remains ineligible for automatic scientific recovery.

1. Save a baseline with recoverable frames unchecked. Note its base name, margin, framing and selected shutter speeds.
2. For a comparison, use **New stack… → Load settings…**, give the run a different base name and start a fresh job. Add one recoverable frame or a small group, preferably where you have few usable exposures. Keep other choices fixed.
3. Click **OK**. Check `Using … selected frames`, the final recovered count and `recovered_indices` in the aesthetic `report.json`. Qualified recovery still needs matching during integration. Explicit rejected-frame overrides are recorded separately. Older preparations without candidate transforms require fresh preparation.
4. At equal zoom, stretch and crop, compare the limb, fine streamers, background gradients, color and gaps. Toggle filters off. Keep the extra frames only if the comparison supports them. More frames alone do not establish an improvement.

#### Prominence highlight recovery

The same-exposure Bayer reconstruction in `scripts/audit_bayer_peak.py` is diagnostic only. On the 26-frame test sequence, the quadratic model predicted one of three clipped red sites about 32% below its recorded value. The aesthetic export retains the clipped reading wherever no other exposure passes the checks.

New aesthetic stacks enable this option under **HDR build**. With **Both**, only the aesthetic stack receives a separate estimate. The ordinary master remains the default preview. Open the additional `_aesthetic_highlights` file to inspect the result or to export that version to Eclipse Image Processor. Its `_aesthetic_highlights_mask` companion marks modified pixels with 255 and unchanged pixels with 0. Both follow the selected FITS or TIFF format. If the detector finds no eligible pixels, no companions are written.

The detector looks for isolated saturation footprints up to 19 pixels across, centred from 2 pixels inside to 12 pixels outside the fitted lunar radius. It requires a red brightness drop of more than one stop next to a contributing sample from the same exposure. It rejects nearby clipping in other channels. It checks other registered exposures for valid RGB samples at least one pixel outside the fitted Moon. It normalizes each channel using nearby unsaturated pixels of similar green brightness, then checks local scatter and agreement with the recorded green and blue. The best qualifying red replaces the clipped value only if it meets the clipped lower bound. Otherwise the clipped reading remains an estimate. The blend keeps the recorded green and blue and uses one quarter of the trial feather weight. The final fraction depends on the weight of the measured stack. The shortest eligible exposure takes priority. Unsupported pixels stay unsupported.

The accompanying `_aesthetic_highlights_sources.csv` lists zero-based output coordinates, input indices, visible candidate count and blend share. A blank donor and zero confidence mark a clipped fallback. Confidence ranks local agreement and is a heuristic, not a probability. The true red intensity remains unknown. Compare the estimate against the ordinary aesthetic master before using it. The thresholds are experimental and have been tested on one sequence. The temporary aesthetic report records the contributing frames and number of changed pixels under `highlight_recovery`.

#### Aesthetic rotation refinement

Fresh **AEL-style visual** jobs begin with the conservative translations. The selection dialog also checks recoverable frames by default if they pass the independent path and aesthetic brightness checks. Clear any unwanted frames before continuing. In **Both**, the scientific selection and its translations remain separate.

If a frame initially had only one registration path, aesthetic recovery checks later measurements through other frames before deciding. Every available triangle must agree within the registration tolerance. The review records each disagreement in native pixels under `completed_cycles`. Start a fresh job to reassess an older saved visual selection.

##### The three rotation passes

A **pass** is one attempt to improve a frame’s alignment before HDR integration. CoronaHDR first measures the horizontal and vertical shifts using conservative registration. Under **New stack → Alignment → AEL-style visual**, choose how far to refine that starting position.

The passes are cumulative. Choosing **3** runs all three stages. If a proposed correction fails verification, CoronaHDR keeps the last reliable alignment, which may be the original shift. During integration it applies **one final transform** to each original calibrated frame. This avoids the blur that repeated resampling could introduce.

| Stop after | What it adds | When to choose it |
|---|---|---|
| **1 pass** · Fastest | FFT searches for rotation and shift | Quick test, or a well-tracked sequence with little field rotation |
| **2 passes** · Moderate time | ECC fine-tunes the match to the reference | Routine processing when one reference shows clear coronal detail across exposures |
| **3 passes** · Longest, desktop default | A temporary stack provides a second comparison | Final integration of widely bracketed exposures, especially when noise or changing conditions obscure detail in the reference |

**How to decide.** At 100% zoom, inspect fine streamers away from the Moon, where a small angular error produces a larger displacement. If they look sharp after one pass, you may already have enough precision. Try two passes if you see softened or doubled edges. Choose three when different exposures reveal different parts of the corona and a single reference is hard to match. Compare runs at the same stretch and zoom with preview filters off.

For the **26-frame sequence** below, we recommend three passes for the final integration. The extra comparison helped frame 18 slightly. Other frames kept their earlier alignment, so the extra processing time may bring little visible improvement on a well-aligned sequence.

**Pass 1 — Find a starting angle.** Starting from the measured translation, the solver tries rotations from −2° to +2° in 0.1° steps. For each angle it uses fast Fourier transform (FFT) correlation to find the best shift. It searches again near the strongest match in 0.01° steps. The wider search helps identify peaks beyond the allowed range. The final accepted angle must stay within **±1.5°**.

**Pass 2 — Refine the angle and shift together.** The FFT search tests discrete angles, so the best match can fall between steps. Enhanced correlation coefficient (ECC) alignment starts from pass 1 and adjusts rotation and translation continuously at quarter and half resolution. It checks whether another iteration still moves the image and whether agreement holds on coronal regions left out of the fit. If the fit is unstable or agreement gets worse, the earlier solution remains available for verification.

**Pass 3 — Compare against other exposures.** CoronaHDR builds a temporary median image of coronal detail from the reference and up to eleven verified frames. It leaves the frame under test out of its own comparison. Each usable pixel needs at least three other contributors. The solver fits a small correction on alternating sectors around the Moon and tests it on the remaining sectors. The correction must improve agreement with **both** the median and the original reference. With too little overlap or no clear improvement, the previous alignment stays in place.

**Worked example from frame 18.** The angle tells you how far the frame turns. Correlation tells you how well the coronal features line up. Each pass estimates the same angle, so do not add the angles together.

| Stage | Angle | What the checks showed |
|---|---:|---|
| FFT | +0.680° | Initial match, correlation 0.95456 |
| ECC | +0.828° | Improved the reference match to 0.95530 |
| Provisional stack | +0.793° | Accepted using frames 4, 20, 24, 8 and 5 |

**Did frame 18 get worse when the angle decreased?** No. Turning it back by about 0.035° improved both matches slightly. Pass 3 compared the same 73,972 test pixels before and after that adjustment.

| Comparison in pass 3 | Before (+0.828°) | After (+0.793°) | Change |
|---|---:|---:|---:|
| Other frames’ median | 0.967265 | 0.967509 | +0.000244 |
| Original reference | 0.955392 | 0.955584 | +0.000192 |

Both gains cleared the required +0.0001. The change is small and may be hard to see by eye. Compare scores **within** each check because the FFT replay, pass 2 and pass 3 use different comparisons. In this run the rotation review recorded **7 rotated frames, 18 translation fallbacks and 1 fixed reference**. A fallback keeps the exposure available for integration.

The visual solver tests the original shift and candidate on identical held-out coronal pixels. A rotation must be within ±1.5°, improve correlation by at least 0.0001, reach 0.650 correlation and pass an independent rigid fit within one verification pixel (at most four native pixels). Recovered frames must still pass aesthetic matching with the new pose.

With standard aesthetic feathering, CoronaHDR compares the combined support of the selected poses with the original translations before integration. It looks for newly enclosed gaps from 0.8 to 1.2 fitted lunar radii, excluding the central occultation and open boundaries. A rollback must restore measured coverage without opening another enclosed gap. When two poses restore the same number of pixels, the solver gives up the smaller correlation gain. It rechecks brightness matching after a rollback. The `limb_coverage` section of `report.json` records the decisions and any remaining losses. No missing colour is reconstructed. The experimental share and adaptive weighting modes use different weights and skip this check.

The final stack uses one transform per frame. If a later pass fails, an earlier verified rotation can survive. If no rotation qualifies, the frame keeps its measured translation. In `report.json`, `rotation_refinement` records the decision, original matrix, available scores and fallback reason by frame index. Check native-scale details near the limb and outer streamers. A fallback can retain real field rotation. Saved results retain their original geometry. Start a fresh job to apply refinement.

### Reading the log

**Show log** expands recent messages. **Hide log** collapses them without stopping recording. **View log** opens the full log and updates while the job runs. **Copy log** copies its contents. **Copy log path** copies its location. The temporary job contains `process.log`. After completion, look for `<base>_<mode>.log` beside the masters. Review paths and camera identifiers before sharing a log.

The warning panel shows the latest four distinct warnings. A warning can describe a limitation of the chosen method even when the run succeeds. If the run stops, read the final error and the lines immediately above it. The example fragments below omit filenames, counts and timings that vary by job. Frame indices start at **0**. Progress counters such as `3/9` count completed work.

#### Measuring speed and memory

Choose **More → Performance** before starting or resuming a stack. The app remembers your preset on this computer. The preset changes how many tasks can run at once. It leaves the image processing settings and frame selection unchanged.

| Preset | When to use it |
|---|---|
| **Automatic** | Default. Adapts the worker count to the processing stage, available memory and image dimensions. |
| **Balanced** | When using other applications. Limits parallel frame workers to half the logical cores, with a minimum of one, and budgets up to 40% of available memory for these tasks. |
| **Maximum** | When stacking is the priority. Removes the additional concurrency caps for defect preparation and integration. Memory limits and pressure checks still apply. More workers may give little benefit on a busy drive. |

Independent frame workers scale with the number of frames, logical cores and available memory. Automatic and Maximum leave one logical core free and budget up to 60% of available RAM. Balanced leaves half the logical cores free and budgets up to 40%. Detector scans have a separate, stricter memory budget of up to 25% of total RAM and 50% of available RAM (40% in Balanced). Automatic and Balanced cap defect preparation at three workers and integration at eight to limit concurrent disk access. Light preparation budgets each worker’s disk-backed output maps, native input and row-band scratch, with a separate allowance for the serial light RAW decoder. Calibration input decoding uses up to four workers. Calibration-master bands, reference ranking, independent translation pairs and reference radiometry use bounded worker pools. Registration inputs budget 512 MiB per worker.

Light preparation keeps decoded native samples in the bounded worker queue and writes compact bin8 matching images and registration planes alongside the prepared maps. Defect detection stores sparse candidate coordinates and bit-packed eligibility. When a verified original preparation is available, defect handling stores only the changed image pixels and shares unaffected masks with that preparation. The original preparation must remain available to reopen the defect profile. Integration uses memory-bounded larger row bands for more sequential storage access. Repeated folder runs can reuse a previous calibration and preparation after verifying the original files and their metadata sidecars. The desktop asks whether to reuse the saved calibration decisions or rebuild them. Older preparations without recorded sidecar checksums are rebuilt for automatic reference selection.

During processing, the live panel shows the stack worker’s CPU use, resident RAM and speed. **100% CPU** means all logical cores are fully occupied; the equivalent number of fully occupied logical cores appears in parentheses. The speed switches between frames per minute, rows per second and file transfer rate. A dash means there are too few recent measurements. The panel updates once per second without requiring a profile. Memory uses binary units (1 GiB = 1,024 MiB). Compare elapsed time for the same stage and inputs when trying a different preset. Higher CPU use alone does not tell you whether the stack finished sooner.

Detailed job reports are recorded by default. To disable recording for the session, uncheck **More → Performance → Record performance report** before starting a stack. Use **Open performance report…** in the same menu to select a saved `performance.html`.

The log shows elapsed time, CPU time, memory and worker counts. Divide CPU seconds by elapsed seconds to estimate average cores used. For example, 90 CPU seconds in 60 elapsed seconds means 1.5 cores on average. A stage reading large images from an external disk may spend much of its time waiting. The log's peak resident memory covers the process lifetime.

To profile the desktop itself as well as the stack worker, launch from a source installation with profiling enabled.

**macOS or Linux**

```sh
CORONAHDR_PROFILE=1 uv run --locked coronahdr
```

**Windows PowerShell**

```powershell
$env:CORONAHDR_PROFILE = "1"
uv run --locked coronahdr
Remove-Item Env:CORONAHDR_PROFILE
```

Run a stack as usual. Open **performance.html** in the temporary job folder after processing finishes. Choose a metric and move across the chart to see which stage was running. **performance.csv** lists stage and operation totals. **performance.json** includes the individual samples. Copy these files before cleaning up the job. The desktop writes its own report on exit under `scratch/desktop-…` in the default working directory. Its console message gives the exact location.

![Actual CoronaHDR performance report with a CPU core timeline, worker counts and stage wall and CPU time](docs/images/performance-report.png)

*Performance report from the 63-frame run before the latest sparse-preparation improvements. The 34-minute 48-second run reached 8.93 logical CPU cores at its peak. Several disk-heavy operations averaged one to two cores. This report helped identify preparation, persistent hot-pixel processing and integration as optimization priorities.*

The profiler samples roughly twice per second and checks the job folder size every five seconds. Short peaks can fall between samples. Swap and available memory cover the whole computer. Disk counters cover the process across all drives. Stage times include nested stages, and operation times add the work of concurrent threads. Adding them together double-counts work.

Worker counts depend on available memory, image size and the operation. Ordered frame processing reduces concurrency under memory pressure or when swap grows rapidly. It gradually restores workers to the original budget when pressure and swap remain stable. The app preserves input order when combining results.

During integration and final export, the desktop warns after 60 seconds without a progress update. A slow drive or a long calculation can cause this. Keep the work and output drives connected. The warning clears when progress resumes. **Saving** and **Verifying** show progress for the current file. CoronaHDR computes a SHA-256 digest while copying and checks the saved file against it.

The third rotation pass reuses aligned feature crops when memory permits. Empty bands in temporary integer FITS masks can occupy less disk space on filesystems that support sparse files. The masks retain their full dimensions and read back as zeros in those bands.

##### Performance benchmarks

These targeted benchmarks use real RAW acquisitions and retained preparation data on a 10-core Mac with 24 GB of RAM and external working storage. They compare individual operations before and after the recent optimizations.

| Operation | Previous | Optimized |
|---|---:|---:|
| Decode and cache 12 bias frames | 3.13 s | 1.81 s |
| Retrieve one bin8 matching plane | 338 ms | 3 ms |
| Retrieve three registration views | 527 ms | 7 ms |
| Defect overlay for a frame with 167 qualified repairs | 1,254 MiB | 416 MiB |
| Integrate eight frames on a 2048 × 2048 crop | 6.07 s | 1.70 s |

The compared pixels and masks matched exactly. The retrieval benchmarks exclude the one-time generation of cached views. The second integration pass may have benefited from the filesystem cache. At the measured per-frame storage savings, a 63-frame defect profile of this size could use approximately 50 GiB less disk space. A complete repeat of the same acquisition is needed to measure the overall runtime and storage improvements.

Developers can run `uv run --locked python scripts/benchmark_resources.py` for a synthetic worker, storage and image-band comparison. The script checks numerical agreement and uses disposable files in the default scratch folder. Run it while other stacks are idle.

#### Normal progress

| Log fragment or status | Meaning and action |
|---|---|
| `Inspecting image folders` · `lunar mask fit` | CoronaHDR is reading metadata and fitting the Moon for exclusion. The residual is in native pixels. This measures the limb fit, not the accuracy of coronal registration. Investigate unusually large changes between similar exposures. |
| `Loading bias calibration frames` · `Building bias master 1/1` · `Building dark master 1/3` | Individual calibration folders are being read and masters combined. Frame and row counts show progress within each operation, and each dark exposure/temperature group has its own master. |
| `Correcting flat master` · `Normalizing flat master` · `Prepared full field` | The flat master is corrected and normalized before full-resolution light preparation. Keep the temporary drive connected. The progress bar restarts for each activity. An animated bar means the count is unknown. |
| `Ranking reference candidates` · `Registering translations` · `Checking reference radiometry` | Reference scoring, translation registration and reference-level brightness checks are separate operations. |
| `Accepted … frames` · `canvas` · `origin` | This is the current registration result. A union spans the transformed fields. An intersection uses their overlap. Shape is height × width and origin is in y, x order. A negative origin can be normal after alignment. |
| `Stack refinement with … verified contributors` · `Stack pass …` | Pass 3 is testing a correction for each frame. A failed correction leaves the previous alignment available. Check the final integration count separately. |
| `Registration complete` · `integration deferred until frame selection` · `Checking recovery` | Geometry is ready. Allow the extra tests to finish, then look for the review dialog. No final HDR has been written at this stage. |
| `Using … selected frames` · `Checking scientific radiometric consistency` | This is the requested set. Scientific checks can still exclude frames. Compare with the final count. |
| `Empirical match … gain` | Aesthetic processing is matching brightness and smoothing the transitions between frame weights. Gain is a fitted multiplier. Compare unusual values with adjacent frames for haze or exposure errors. |
| `HDR rows 4128:4224 of 4690` | Integration has reached row 4224 of this canvas. Writing masks, intermediates and final files can take more time after the last row. |
| `Saving requested linear intermediate images` · `Saved … intermediate` | The selected stages are being written to temporary storage. Check free space if this slows down. |
| `Feathering frame` | Standard aesthetic processing saves per-frame weights beside the prepared arrays in `feather-cache-v1` (about 4 bytes per pixel per frame for each distinct set of weights). A hit reuses verified weights. Changed masks or settings trigger recomputation. Uncached means saving was unavailable and processing continues. Experimental weighting bypasses this cache. You can delete this subfolder between runs to reclaim space. |
| `PERFORMANCE` | `wall` is elapsed stage time, `cpu` is processor time and `process_peak_rss` is peak resident memory since the process started, displayed in B, KiB, MiB, GiB or larger units. macOS can also show I/O block counts. The worker count adapts to available memory and CPU cores. One worker is normal when memory is limited or unknown. A timing line alone does not establish success. |
| `Reused matching preparation` · `Resumed completed acquisition` · `Reused completed defect handling` | Earlier work passed the applicable reuse checks. A completed result may go straight to copying final files. Use a fresh job to change the selection if review is skipped. |
| `Final … HDR` · `Checking published output files` · `Completed` | Check the count actually used and how many were recovered. Wait for output verification. Here “published” means saved to the chosen local output folder. |

#### Warnings and decisions

| Message or symptom | What to check |
|---|---|
| `Aesthetic HDR uses empirical` · `Empirical planes` · `Relative radiance only` · `RAW validation remains camera/dataset specific` | These describe processing limits. Use the scientific result for relative brightness comparisons. Check a new camera or sequence against individual exposures. A smooth result cannot establish an absolute radiance scale or prove faint detail. |
| `body serial unavailable` | Verify that every file came from one physical camera. The assigned acquisition ID cannot establish that fact. |
| `No thermal-dark correction` · `No dark-flat correction` · `pedestal-only` | Bias removes detector offset. Thermal signal can remain. Review the dark and flat roles and rerun with compatible calibration if available. |
| `Frame … rejected` · `Unreliable coronal registration` · `Single-path transformations` | Inspect the named frame, overlap and `registration.json`. An initial single path may gain a second check when later frames are registered. Check the final recovery decision. Test a wider search only for plausible motion. Inspect clouds, tracking, focus and clipping when contrast is weak. |
| `failed strict radiometry` · `geometry retained for aesthetic review` | Position was measured but brightness disagrees. Aesthetic recovery may be tested. Wait for **Review frame alignment**. This message does not promise a selectable frame. |
| `No second registration path` · `Registration paths disagree beyond tolerance` · `Insufficient held-out support` · `Excessive held-out disagreement` | Recovery lacks consistent geometry, enough independent samples or a reliable brightness match. Leave the frame out. Check overlap and sky conditions. |
| `No selected frames at … s` · `additional frames rejected` | Check which shutter speed was lost. Missing short exposures can leave clipped highlights. Missing long exposures can weaken faint coverage. Review the final report before deciding whether to rerun. |
| `translation_fallback` | The frame kept its measured shift. Inspect its reason in the rotation review and compare detail with the translation-only stack. |
| `Defect candidates frame` · `persistent detector defects confirmed` · `insufficient … displacement` | Candidate counts are preliminary. Check the confirmed count and whether the policy was applied. With too few repeats or too little motion, samples stay unchanged. Do not interpret zero confirmations as proof of a clean sensor. |
| `Valid coverage` · `lunar-region gaps` · `other gaps` · `unresolved saturation` | Check **More → Show lunar coverage of last stack** and the full-resolution support mask. Saturated positions are already included in the gap counts. Do not add them again. If saturation falls outside lunar masks, check whether a usable shorter exposure was excluded. |
| `Could not preserve filter coverage` · `AEL corona filters unavailable` | Keep the matching settings JSON, master and temporary files together. Reopen the original master. If approximate geometry is offered, verify it before filtering. The image may still be usable without filters. |

For example, `lunar-region gaps 1200`, `other gaps 30` and `unresolved saturation 20` means **1,230 unsupported positions**. The saturation count describes 20 of those positions. Inspect the reported overlap to see whether any are outside lunar masks.

#### If processing stops

| Error or symptom | Next step |
|---|---|
| `Processing cannot start` · `Invalid … folder` · `Automatic folder preparation requires a single … RAW acquisition` | Check the named folder and item. Select a nonempty lights folder with one compatible RAW acquisition. Check calibration folders too. Keep generated files and nested directories outside all inputs. |
| `Incompatible … acquisition` · missing detector metadata | Compare model, serial, ISO, optical settings, exposure and RAW layout. Separate mismatched sessions. Use an explicit recipe only for metadata you can verify. |
| `Camera serials differ or are missing from some files` | Check all selected folders, including calibration. Automatic processing stops when serials conflict or only some files have them. Separate camera bodies and use an explicit recipe if you can independently verify missing identity information. |
| `No closed lunar limb` · `Incomplete lunar limb` · `Unreliable lunar exclusion fit` | Inspect the named exposure for a clipped, faint or incomplete disk. Use a clean subset with a measurable limb or supply measured geometry in an explicit recipe. Changing the final margin cannot repair a failed fit. |
| `Calibration … mismatch` · `Exactly one compatible dark` · `Insufficient positive corrected flat samples` | Check sensor dimensions, Bayer pattern, ISO, optical setup, dark exposure and temperature. Remove duplicates from the selected set. Check the flat signal and whether the offset was already subtracted. |
| `Fewer than two reliably registered frames` · `Select at least two qualified frames` · missing reference | Restore the correct original reference and at least one overlapping qualified exposure. If the available set changed, start fresh. |
| `Excessive empirical gain` · `no longer passes post-matching checks` | If you picked a different reference, retry with the automatic frame first. Review the indicated exposure and its metadata before excluding a frame. |
| `confirmed outliers exceed` · `Defect confirmation requires matching sensor` | Check the input grid and detector metadata. Inspect individual exposures. A comparison run with detection disabled can isolate the issue. |
| `hashes do not match` · `No validated automatic profile` · missing cache | Reconnect the original drive and restore the correct originals, preparation and geometry as a set. If files changed or the cache was deleted, prepare a new job. |
| `This job is still processing` · `No unfinished folder jobs found` | Check for a running worker. Choose the original temporary folder containing `CoronaHDR Jobs` or the older hidden `.coronahdr-jobs`. Selecting the final image folder will usually find nothing. |
| Disk full, permission error, `Cannot write process log` or `Could not save the job log` | Check free space and write access on both drives. Preserve the existing job and copy the temporary log if available. Correct the path or storage problem before resuming. |
| `Processing failed` · `Could not verify published outputs` · missing master | Check the first specific error near the end of the full log. Confirm all expected files exist and open. Keep temporary data until verified. Choose a new base name if partial files block a retry. |
| `Cancelled` · `Processing stopped by user` | **Cancel processing** requests a stop. Closing the main window during processing also requests cancellation. Wait for the worker to stop. Use **More → Resume or revise a stack…** to look for retained stages. |

### Inspect the result

**Open result folder** opens the final files. **Open processing files** opens the retained result with reports, masks and per-frame data. In Both mode, inspect the `scientific` and `aesthetic` subfolders separately. Keep the settings JSON beside the master so the app can verify saved filter coverage against the image.

Choose **More → Show lunar coverage of last stack** after completion. **Cyan** means some frames were masked by the Moon but valid data remain. **Blue** marks unsupported positions inside the combined lunar masks. **Orange** marks other gaps. The overlay is sampled. Use the log and `report.json` for counts. In [exposure seam inspection](#checking-an-aesthetic-stack), orange has a different meaning.

![Lunar coverage with a blue central gap, a thin cyan rim and orange gaps along the detector boundaries](docs/images/coverage.png)

In this example the cyan rim contains usable measurements. The orange corners come from incomplete overlap at the canvas edges. If a prominence appears cut off, check whether the blue gap reaches it. A negative lunar margin can retain more edge samples at the risk of a bright rim. Preview filters cannot fill a gap.

## Preview and export

Use **Open HDR…** or the completed preview. Expand each section by clicking its heading. Collapsing a section hides the controls and keeps their settings. The original linear master stays unchanged. Drag a stretch, saturation or filter strength slider and release it to update the preview. Rendering and export progress appear in the status bar at the bottom of the window, keeping the image viewport in place.

| Control | Effect |
|---|---|
| **Fit**, **50%**, **100%**, **200%** | Fit shows the full image or applied crop. Half size shows an overview. Use 100% for native detail and 200% to examine edges. Drag to pan outside Fit. Zoom does not set export resolution. |
| **Stretch → Exposure (EV)** | Adjust brightness before the display stretch. +1 EV doubles the input and −1 EV halves it. Start at 0. |
| **Black point / White point** | Raise black to darken the background or lower white to brighten highlights. Values beyond the limits clip. Check faint outer detail and the bright limb before saving. |
| **Midtones / Saturation** | Midtones sets the level mapped to middle gray. Lower it to brighten midtones. Saturation 0 gives grayscale, 1 preserves color strength and higher values intensify color and noise. |
| **Color → Color neutralization** | Apply channel gains estimated from the corona. Compare prominence color before and after. This is a display adjustment. |
| **AEL corona filters** | Combine NRGF, edge-aware WOW and ACHF for quick inspection. Adjust strength from 0% to 100% for the whole combination. **Outer corona** adds optional broad contrast. See [Outer-corona preview](#outer-corona-preview). |
| **Show unfiltered preview** | Toggle at any zoom to compare fine detail at the same stretch. The app reuses matching filtered and unfiltered previews. Changing the image or adjustments may require a new render. Stretched export still computes enabled filters at full resolution. To save without them, turn off **AEL corona filters**. |
| **Export full master for EIP…** | Copy the open linear image and its portable settings. To include prominence recovery, open the highlights image first. See [EIP handoff](#preserve-the-moving-limb-in-eclipse-image-processor). |
| **Crop → Select crop** | Drag a rectangle on the full image. **X** and **Y** start at 0 in the upper left and increase rightward and downward. **Width** and **Height** are native pixels. |
| **Apply crop / Reset crop** | Apply limits the preview and stretched export to the chosen area. Reset restores the full field. Neither rewrites the master. |
| **Save cropped HDR…** | Save a separate linear FITS, TIFF or both without display adjustments. Requires compatible CoronaHDR geometry. If the file lacks geometry or contains unsupported distortions, preserve it and reopen the original master. |
| **Save stretched image…** | Save a 16-bit nonlinear TIFF, PNG or FITS plus `*_validity.png`. Choose a new name if either file already exists. The stretch, applied crop, color and enabled filters are included. |

**Review approximate filter geometry** appears when enabling the filters. Check the Moon center X/Y and radius against the lunar edge. The starting solar center and radius may be inferred from the Moon. Adjust them if you have measured solar geometry. All coordinates use native pixels. **Lunar motion margin** adds protection outside the disk for movement during the sequence. It is separate from the signed stacking margin. If coverage is missing and an approximation is offered, finite pixels are treated as usable. Their geometric coverage is unverified. **OK** applies the values and **Cancel** leaves filters off.

**Filter boundary** defaults to **Observed gap** when the stack has a closed, disk-like missing region near the lunar reference. **Fitted ellipse** approximates that gap. **Manual ellipse** uses native pixel coordinates, two semiaxes and a clockwise angle from horizontal. The motion margin applies only to **Moon circle + motion margin**, the fallback when the gap cannot be measured. An ellipse describes the stacked gap, not the physical Moon.

**Show protected limb and prominences** marks pixels that contributed to the stack but fell under a lunar mask in at least one other frame. CoronaHDR leaves their stretched RGB unchanged by corona filters. Inspect both sides at 100% or 200%. This region can include ordinary corona and single-frame noise. The optional **Protect prominences in ACHF (experimental)** adds a separate emission and rim estimate to the overlay on linear RGB masters with saved coverage. That extra protection affects only the ACHF layer. The overlay stays out of exports.

### Preserve the moving limb in Eclipse Image Processor

Keep the linear master and matching settings together, for example `Eclipse_aesthetic.fits` and `Eclipse_settings.json`. A prominence visible at only one end of totality can survive if even one usable exposure contributes. The master combines different instants. It cannot show when a feature appeared without timing information, or recover light that was always clipped or hidden.

Folder jobs save the handoff automatically. Check the completion warnings before deleting temporary jobs. **Export full master for EIP…** copies one full linear master with a smaller companion that omits the job's folder settings. When filters are enabled, the reviewed solar reference travels with that copy. The original Moon measurement and manual review remain separate. Use **Save cropped HDR…** for a linear crop with translated geometry and cropped masks. Original image metadata, including crop provenance, can still contain paths.

Open the image in EIP and leave **Use CoronaHDR coverage for statistics** enabled. Updated EIP excludes moving-limb pixels from corona statistics while retaining the original samples for **Prominences**. Older EIP 0.7.3 readers use the original coverage and circles and ignore the extension. EIP measures the gap again from the image. Never apply the stacking margin twice.

The version 1 extension lives under `filter_data[filename].context.limb`. Each record is tied to the image SHA-256. `swept_bits` and optional `unresolved_saturation_bits` are row-major, most-significant-bit first, zlib compressed and base64 encoded. Each frame's `used_bits` follows the same encoding over just the true positions in `swept_bits`. A set bit indicates positive weight. Frame indices refer to input records, without assuming chronological order. When at least two comparable EXIF timestamps exist, `exif_elapsed_s` reports whole seconds since the earliest timed accepted frame. Camera times can tie and do not establish contact times. `track` entries contain frame index, x, y and fitted radius in output pixels. Missing measurements are omitted.

**Interpolate missing pixels?** offers **Leave gaps black** or **Interpolate small gaps** for enclosed holes of up to 16 pixels each. Interpolation estimates display values from nearby data. Larger gaps, gaps touching the image boundary and the lunar disk remain missing. If no holes qualify, **Missing pixels in export** offers **Export with missing pixels black** or **Cancel**. The validity PNG records 255 for observed, 127 for interpolated and 0 for missing pixels. Gray in the preview marks missing data. Wait for the export to finish before closing.

## Resume and cleanup

Select the original **Temporary files folder**. CoronaHDR searches both `CoronaHDR Jobs` and the older hidden `.coronahdr-jobs` inside it. Each job has its own folder containing `job.json`. Leave those paths intact to preserve saved references. On macOS press **Command + Shift + .** in Finder to show hidden folders.

- **More → Resume or revise a stack…** searches the current temporary location or asks for the earlier one. In **Resume unfinished work**, check the lights folder, destination, status and job ID. A completed folder job asks for a new base name. Older jobs may request a new destination. A fully staged result may simply be copied again. To change processing settings, use **New stack… → Load settings…** and choose a new output name.
- **More → Clean up temporary data…** lists known locations. **Add temporary folder…** includes another drive. **Remove folder from list** only stops searching that location. Reconnect drives and use **Refresh** so dependencies can be found. Right-click a folder entry to inspect it. Check the output is intact before selecting inactive jobs individually or with **Select all inactive jobs**. Locked jobs cannot be selected.
- Sparse defect profiles depend on their original prepared frames. Keep the original preparation when retaining those profiles for inspection or reuse. A completed published master can be inspected independently of the temporary preparation.
- **Delete selected data…** opens **Permanently delete temporary data?** Review the paths and size estimate. **No** keeps everything. **Yes** permanently removes eligible temporary data. Protected or dependent jobs can be skipped. Read **Cleanup results** or **Cleanup failed** and reconnect any unavailable folders. Deleted preparation cannot be resumed. Losing reports, masks or weights also limits inspection. **Close** leaves the cleanup window.
- **More → About CoronaHDR** lists the application version, author, software dependencies and acknowledgments.

## Command line reference

From a source installation, run `uv run --locked coronahdr` with no arguments to open the desktop. Add `--help` after a command to see its syntax. Replace uppercase placeholders with paths and quote paths containing spaces.

| Command | Options and use |
|---|---|
| `desktop` | Opens the app. Supply `--source PREPARED --geometry-review REVIEW.json` together for a prepared run. Verify the reference, check **Use** for frames with reviewed geometry, choose **Aesthetic** or **Radiometric**, set the margin and folders, then **Build HDR master**. **Preview source master** shows the earlier result. |
| `inspect FILE` | Validate a frame and print metadata and mask counts. `--overrides FILE.json` supplies explicit metadata declarations. |
| `run RECIPE.json --output NEW_FOLDER` | Process an explicit acquisition recipe. Use verified detector metadata, light and calibration roles, a common response group only for compatible lights, and measured lunar geometry. A null reference allows automatic selection. |
| `export-eip RESULT/master.fits --output Eclipse_scientific.fits` | Export a retained stack or a published master with verified settings. Match the source extension and use the correct `_scientific` or `_aesthetic` suffix. Choose a new base name. |
| `aesthetic PREPARED --geometry-review REVIEW.json --output NEW_FOLDER` | Reuse a prepared disk run and matching geometry. `--indices 0 2 3` selects zero-based frames and must include the reference. Omit it for all reliably registered frames. `--lunar-margin` accepts −4 to +4 and defaults to 0 px. This command uses the supplied geometry as saved. It does not run the desktop rotation passes. `--work-directory` chooses scratch storage. |
| `audit RESULT` | Print diagnostic JSON. Add `--cache PREPARATION_WORK` for split-frame comparisons. See [Checking an aesthetic stack](#checking-an-aesthetic-stack). |
| `demo --output NEW_FOLDER` | Create and validate a synthetic example. Add `--cfa` to exercise Bayer calibration and demosaicing. |

For `aesthetic`, `--feather` sets the weight taper width in native pixels (default 192, positive). `--weight-sigma` controls smoothing of weights (default 8 pixels, zero allowed). Leave `--share-entry` and `--adaptive-limb` off for standard weighting. These optional experiments are mutually exclusive and described below.

## Outer-corona preview

Enable **AEL corona filters**, check the geometry, then select **Outer corona**. At any zoom, switch it on and off with the strength slider unchanged. The slider scales all enabled layers together. The enhancement is off by default and affects only the filtered preview and nonlinear export.

CoronaHDR compares smoothed log brightness at the same reference radius, looking 10° and 20° in both directions. The added contrast fades in between two and three reference radii. It fades out where a comparison lacks sufficient coverage. The reference center and radius may come from the lunar fit, so review them carefully. Broad sky gradients, calibration residuals and dark flanks beside bright structures can become more visible. This is a display aid for broad structure and cannot establish the presence of faint streamers.

## Checking an aesthetic stack

In the desktop app, use **More → Inspect exposure seams…** and choose the aesthetic result folder. For a job with two outputs, choose its aesthetic subfolder. The inspection needs the retained per-frame weights. An exported FITS or TIFF alone cannot show exposure changes.

Toggle **Orange overlay** to compare changing frame contributions with the green channel. Brighter orange means a larger change to the right or below. **Actual pixels** shows the native resolution. **Peak share change** and **Peak limb brightness change** jump to the two measurements independently. The second button appears when supported neighbors exist in the reference limb band.

| Peak share change | Peak limb brightness change |
|---|---|
| ![Orange transitions near the top right detector edge](docs/images/seams.png) | ![Orange exposure overlay at the bright upper lunar edge](docs/images/limb-seam.png) |

In the example, the largest change in contributing frames is **100%** at the edge of the field (x 5502, y 15). The strongest brightness jump near the Moon is elsewhere (x 2957, y 2310), with only **15.2%** change in frame contributions. Toggle orange off at both locations before deciding whether a visible line follows the exposure transition.

Run these checks on an aesthetic result folder containing `report.json`, `master.fits`, the aggregate FITS masks and each `frame_NNN/weight.fits`. They print JSON and leave the images unchanged.

```bash
uv run --locked coronahdr audit RESULT
uv run --locked coronahdr audit RESULT --cache PREPARATION_WORK
```

The clipping counts split unresolved saturation by overlap with any transformed lunar mask. These are subsets of unsupported pixels. The seam check measures the fraction of frame shares redistributed between neighboring supported pixels. A value of 1 means complete turnover. Inspect the reported zero-based location in the linear master before concluding there is a visible seam.

When the reference frame has a fitted lunar disk, `seams.limb` compares supported neighbors within 12 pixels outside that disk. It reports the 99th percentiles of frame share turnover and absolute green-channel brightness differences in linear master units. Compare runs with matching geometry and intensity scales. Real gradients and noise can raise the brightness statistic even when frame shares change smoothly.

For detail checks, point `--cache` at the retained directory containing `prepared_000` and its siblings. The check pairs frames of equal exposure, omits unmatched frames, and compares disjoint groups using green-channel Gaussian differences at 1–2 and 3–6 pixels. It reports median sector correlations at three lunar radii. Null means insufficient usable sectors. The groups share calibration, transforms and empirical fits. A weak correlation cannot distinguish blur from poor signal.

To experiment with gradual exposure changes, add `--share-entry` to `uv run --locked coronahdr aesthetic SOURCE --geometry-review REVIEW.json --output NEW_RESULT`. This CLI-only option divides each taper interval among eligible frames in proportion to their untapered reliability. Exported frame weights become normalized shares and aggregate weight is approximately one wherever supported. Compare against the default with identical geometry, frame selection and margin. The experiment needs additional disk space and processing time. It does not fill gaps or alter scientific processing.

For a localized experiment, use `--adaptive-limb` instead of `--share-entry`. This requires a fitted reference disk. Within 12 pixels on either side of the fitted limb, the algorithm raises normalized shares to the power 0.6, renormalizes them to the original total weight and blends back to standard weighting with a smooth cubic taper. It leaves unsupported samples excluded. The exponent and width were selected on one test sequence. Lower gradients can also indicate lost real contrast. Inspect the result before using it.

With `--cache`, the audit also reports `detail.outer_radial` at 2.85 and 4.65 lunar radii. For each usable sector it measures agreement along 73-pixel radial segments, removes broad angular trends and compares the aligned profiles with two profiles offset by 24 pixels in either direction along the arc. Compare the paired sector scores and the number above control. Weak agreement does not establish whether faint streamers were blurred. The control is descriptive and has no significance threshold.

## Credits and license

CoronaHDR is licensed under the [MIT License](LICENSE). The AEL filter implementation includes code by Pere Guerra Serra under the [AEL MIT notice](src/coronahdr/_ael_filters/LICENSE); the AEL registration implementation also retains its copyright and permission notice in the source. Preview color neutralization draws on Eclipse Image Processor and eclipsetools; their notices are in [third-party licenses](docs/third-party/).

Research and inspiration include [eclipsetools](https://github.com/naavis/eclipsetools), [EclipseForgeHDR](https://github.com/naugustin77/EclipseForgeHDR), [Umbra](https://github.com/LudoRey/umbra), [Gava’s thesis](https://matheo.uliege.be/handle/2268.2/4511) and the [Cloudy Nights eclipse-processing discussion](https://www.cloudynights.com/forums/topic/888126-solar-eclipse-image-processing-achf-fnrgf/). Inspiration does not imply that code from each project was incorporated or that its authors validated CoronaHDR.

Direct dependencies include NumPy, SciPy, scikit-image, Astropy, tifffile, rawpy/LibRaw, OpenCV and PySide6/Qt. They and their dependencies have their own licenses. The app’s **More → About CoronaHDR** window lists the available package-license information and project links.
