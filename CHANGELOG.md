# Changelog

Earlier versions: see the [Releases](https://github.com/dlvkz/u1-scan-studio/releases) page.

## Unreleased

Includes U1 Scan Studio [1.3.1](https://github.com/dlvkz/u1-scan-studio/releases/tag/v1.3.1) and
[1.3.0](https://github.com/dlvkz/u1-scan-studio/releases/tag/v1.3.0): model builds on recent AMD Radeon cards (Windows) and
NVIDIA RTX 50 cards, the camera path is chosen automatically, fewer false "toolhead path not clear" stops, text in the logs
can be selected, Python 3.11 on the Mac (macOS 27), an hourly update check.

Also includes U1 Scan Studio [1.2.1](https://github.com/dlvkz/u1-scan-studio/releases/tag/v1.2.1): scans no longer crash or freeze
on Windows, updates install from the app (Windows installer and Linux package), the port check, the build bar on the scan
cards, `--no-repair`. What that version has from this fork is listed here too; cloud builds, dark objects and the color
changes are only in this fork.

### Added

- **macOS on Apple Silicon** (macOS 14 or newer). `setup_mac.sh` sets everything up and makes `dist/U1 Scan Studio.app`.
  Models are built on the Mac's own GPU (Metal): about 11.5 min at Standard on an M4 Pro.
- **Building in the cloud** (optional, off by default; Windows, Linux, macOS): *Build on > Cloud (Modal)* builds the model on
  a rented NVIDIA A10 at [modal.com](https://modal.com) with your own account. Everything is tested before the graphics card
  starts, and trained data and finished models are kept there until they have arrived, so that an error does not cost the
  build twice. Setup installs the `modal` package on every system.
- **Dark object** (Auto / Yes / No; `--dark auto|on|off` in `tools/process_scan.py`): black objects lost their upper part
  against the black chassis. The build now recognises them and carves again with a higher threshold. This recovers the
  height; glossy black parts still need a matte, light coating.
- **Delete** a whole scan, or a single model of it, in the scan's page. Refused while a job works on the scan.
- **Files > STL for CAD**: a small closed STL (at most 8,000 triangles, small holes closed) that CAD programs can turn into a
  solid; the full model has far too many triangles for that.
- **Repair** in the scan's page: removes the thin walls and fills the hollows that a build leaves under an object, where no
  photo could see. It also runs at the end of every build. **Paint** marks other places to repair on the 3-D model. The
  model before the repair is kept.
- Step, progress bar and time left of running jobs on the **Jobs** page and in **My scans** (on the scan's card and in its
  page), for cloud builds too.

### Changed

- The model is trained on every photo. Whole bed heights (14 to 33 % of the photos) were held out for the quality number
  (PSNR); it now comes from small image tiles spread over all photos, so it is not comparable with earlier values.
- Brightness and color are balanced per photo, not only per view: the camera's exposure and the room's light change within
  a sweep.
- A stroke that turned the disc too little is continued, at most twice in a row, instead of ending the scan. It still stops
  when the disc did not move, turned too far, or its base slid. One unreadable photo no longer ends the scan either.

### Fixed

- Backgrounds were matched to a photo by the brightness of the whole picture, which was 15 to 38 % off in tests with an
  object filling 12 % of it.
- Darker photos for shiny objects were missing in bright light, where the camera's gain is already near its lowest value: the
  rest is now taken from the exposure time. Photos that could not be taken are reported. The auto
  exposure is now read once it has settled, and the photo is looked for until the camera has answered.
- Colors: blown-out pixels no longer shift the hue, and the darker photos are brought to the same brightness before mixing. Tones
  brighter than white are compressed, so that detail on light surfaces is kept.
- Poor Wi-Fi: a printer that cannot be reached for a moment no longer ends the scan. Moves are only sent again when the
  connection never came up, so none can run twice.
- Object height: light that changes during the measurement (daylight, a lamp) was taken for an object, 262 mm tall in one
  case. The app now compares the last clear height again under the same light.
- Extended firmware: after a pause, the camera's first picture was up to about 1.5 s old and could show the bed still moving. It
  is no longer used. It made a 120 mm figure measure 106 mm.
- Desktop window: when another program uses port 8765, the app takes the next free port instead of showing that program's page.
- Colours in the Orca project (3MF): in bright light, surfaces facing up were overexposed and got the wrong filament (orange
  turned yellow). Such surfaces now take the colour around them.
