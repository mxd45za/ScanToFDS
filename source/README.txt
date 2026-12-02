ScanToFDS (Scan to Fire Dynamics Simulator)

ScanToFDS uses English by default. Add --CN to switch the progress page and workbench to Chinese, for example, python source/scantofds.py scene.ply --CN. Both languages use the same recognition models and FDS export logic.

Keep source and cases in the same parent directory. The full local source includes PointNeXt-S CPU inference, photo-assisted recognition, geometry reconstruction, the workbench, feedback training, FDS export, and the current model weights.

First use

Install 64-bit Python 3.12 and put your PLY file in cases. Run the following commands from the extracted ScanToFDS project directory.

Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r source\requirements.txt
.\.venv\Scripts\python.exe source\scantofds.py --check

Linux
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r source/requirements.txt
./.venv/bin/python source/scantofds.py --check

Installing dependencies for the first time requires an internet connection. The package includes the model weights. Generation runs on the CPU and the workbench opens in a local browser. Use FDS or GFDS to solve the exported case.

Open the workbench on Windows

python source/scantofds.py cases/15_equipment_room/15.ply

The workbench replays generation at 4x speed. Objects of the same class appear in one frame. You can pause, step through frames, or drag the timeline.

Export directly with preset case settings

python source/scantofds.py cases/15_equipment_room/15.ply --out cases/15_equipment_room/15_equipment_room.fds

Add --progress to display browser progress during a direct command-line export. The "Local entry point" label displays the full path to the running scantofds.py, which helps identify an older copy.

To evaluate fresh recognition, add --fresh-recognition and use --out to select a different output file. This reruns PointNeXt-S, uses the original PLY file's SHA-256 to exclude saved edits and training samples from that scan, and uses feedback from other scans. The report records this mode in review.independent_recognition. Training updates the downstream correction models. The initial PointNeXt-S weights come from upstream. Independent recognition does not save training submissions.

The workbench saves the FDS file beside the input PLY by default. Use "Browse" at the bottom of the page or enter a different directory. Changing the Job ID (CHID) in "Case ID, flow and time" updates the filename to CHID.fds. The CHID is written to &HEAD and is the prefix for solver output files. The workbench retains the current Job ID after export. Select "New variant" to switch to the next suggested Job ID, such as Lobby_01_v2. When you specify --out, the FDS filename stem becomes the CHID and must meet the Job ID character and length limits.

Background wind (WIND) is available in the same section and is off by default. When enabled, enter the wind speed in m/s and the direction it comes from in degrees. Export writes SPEED and DIRECTION in &WIND. Toggle "Show wind arrows outside the domain" to preview fixed-length arrows on the upwind side of the domain, drawn at the length used for 1 m/s. Under the FDS convention, 0 degrees blows toward -Y, 90 toward -X, 180 toward +Y, and 270 toward +X. For sustained external inflow, check that the upwind boundary is OPEN. Set the boundaries in the boundary and ventilation settings.

When you re-export the same scan to the same path, ScanToFDS reads the existing generation report and restores the saved case settings, including burner locations, power, and RAMP. The workbench flags blocks with a material assignment for review if their position or dimensions change in the new geometry.

Under "Output settings", you can select surface temperature, total heat flux, convective heat flux, radiative heat flux, incident heat flux, adiabatic surface temperature, heat transfer coefficient, and burning rate. These selections are written as BNDF entries, with DT_BNDF setting the output interval. Adiabatic surface temperature is a diagnostic output and does not change the heat transfer conditions.

Clear "Show slices (SLCF)" in the 3D case view to hide all slice previews, or hide individual entries in the slice list. The case settings still determine the slice positions, quantities, and exported SLCF entries.

The top of the case setup page shows the default time, mesh, initial ambient conditions, boundaries, and output settings. Sections start collapsed. Expand a section by selecting its heading. Flow and time, mesh, domain boundaries, output intervals and BNDF, slices, and burners each have a reset button. Materials can be reset by category or for an individual object. Resetting one object restores its category settings where available. Resetting a category preserves individual overrides. Pyrolysis is off by default. Configure burners separately.

Under "Geometry and thermal settings", choose the solid heat conduction model for a category or an individual object. Density (DENSITY), specific heat (SPECIFIC_HEAT), and thermal conductivity (CONDUCTIVITY) are MATL properties. The 1D and 3D models can share these properties when they use the same material. Surface emissivity (EMISSIVITY) affects surface radiation and can use the material preset or a manually entered value.

1D heat conduction through material layers acts normal to the surface. The exported SURF specifies the material, layer thickness (THICKNESS), and rear boundary (BACKING). The interface uses mm for thickness and the export uses m. The OBST dimensions in the gas-phase mesh are defined separately. For 3D solid heat conduction (HT3D), confirm that the selected material fills the solid block. SURF enables HT3D, OBST sets the solid material through MATL_ID, and the OBST determines the heat transfer dimensions. With solid conduction off, the geometry is retained and the default FDS boundary is INERT at ambient temperature. Individual settings take priority. Expand the row to see the material and estimated mass. Prescribed burners can be set separately.

Materials, layer thicknesses, and mass estimates for walls and furniture use preset values or user input. The 1D estimate multiplies the largest face area by the layer thickness and density. The 3D estimate multiplies the confirmed solid block volume by the density.

Pine and polyurethane foam both support pyrolysis with 1D conduction or HT3D. For 1D conduction, enter a material layer thickness. For HT3D, confirm that the block is solid and passes the mesh contact checks. Select a category or object, enable pyrolysis, and expand "Pyrolysis settings". Pine kinetics use A, E, and N_S. Foam kinetics use the reference temperature, heating rate, and pyrolysis range. The reference temperature corresponds to the peak mass loss rate. Both presets provide reaction heat and heat of combustion, which can be changed manually. Reaction products and yields follow the selected preset. BURN_AWAY is available for volumetric 1D blocks with pyrolysis enabled. FDS removes the geometry as solid cells are depleted. The pine preset produces char, so some geometry can remain. HT3D does not support BURN_AWAY. ScanToFDS lists the affected blocks when touching solids use incompatible conduction settings.

Select "+ Add material" to enter density, specific heat, thermal conductivity, and emissivity, or copy and edit an existing material. You can save a reference thickness for 1D use and adjust it for each component. When pyrolysis is enabled for a supported material, you can save the current kinetics with the material. Custom materials are saved to source/config/user_materials.json and can be selected for other categories, objects, and cases. After saving a material, select Apply to assign it to the selected blocks.

Under "Geometry and thermal settings", selecting "Solid conduction off" lets you choose a default wall, fixed temperature, constant net heat flux, or an adiabatic boundary. The default wall stays at ambient temperature and can exchange heat with the gas. Enter fixed temperatures in degrees C and constant net heat flux in W/m^2. A positive flux heats the gas. Select the adiabatic option explicitly to enable it.

In "Ignition and burners", select "Add random ignition point" to add one independent burner on a floor area with full support and clearance inside the domain. Existing burners are retained and the new burner is selected automatically.

The generation replay retains the draft from before review. After submitting geometry corrections, select "View latest reviewed model" to see the current geometry.

Check the current environment

python source/scantofds.py --check

Export checks the mesh, blocks, and openings. Use GFDS or FDS to solve the resulting file separately. Windows and Linux use the native Python in the project-level .venv. On another computer, create a .venv at the project root with Python 3.12, then run python -m pip install -r source/requirements.txt in that environment.

Select a problem object, check "This object was recognized incorrectly", and choose one or more specific reasons. The workbench tries a correction. Confirm the preview to apply it. With multiple reasons selected, the workbench then handles the remaining reasons. If the point cloud or geometry does not support a correction, the workbench identifies the failed check and opens the relevant editor. "Uncertain" simply flags the issue.

"Manual review" has "Objects" and "Unknown object review". Expand categories such as walls, floors, chairs, doors, and windows, then select an object to view or edit its blocks. Doors, windows, and openings are listed under "Objects". "Unknown object review" shows possible missed detections and "Review and score training candidates". Select "Undo last action" or press Ctrl+Z to undo. Draft edits can be stepped back one at a time. Up to 20 submitted reviews and associated training updates can be undone. If another session has submitted newer changes to the same learning file, ScanToFDS reports a conflict.

Select "Show walls and ceiling" to adjust their opacity. The default is 70%. At 100% they are fully opaque and at 0% they are transparent. The slider affects only the walls and ceiling in the preview.

Use the chair trial placement control to locate a candidate in the point cloud and model overlay. When you confirm the placement or mark it as a false detection, ScanToFDS checks the original point evidence and reports whether the sample qualified for training.

"Review and score training candidates" uses confirmed chairs and stools as positive samples and false detections as negative samples. ScanToFDS splits scans into training, threshold calibration, and independent validation sets. It enables a new model only when it correctly accepts more candidates automatically on independent scenes with no false positives. The workbench tells you what is missing when there are too few samples.

"OBST recognition training" uses the current PLY and an FDS file you have reviewed. Select the coordinate system used by the FDS file. Label actual objects with category IDs such as cabinet_001, table_001, and chair_001, and retain explicit XB coordinates. This feature covers individual rectangular blocks and components supported by measured points. Use the corresponding manual review workflow to train openings and the enclosure. Object dimensions and positions are fitted to points in the new scan. A similar record from one other scan gives a suggestion for review. Two or more matching independent scans can allow automatic acceptance when the current geometry passes its checks.

You can also import training examples from the command line. The command below uses the coordinate transform in a matching export report beside reviewed.fds. Without a matching report, the point cloud and the FDS file must already be aligned.

python source/scantofds.py "cases/room.ply" --train-obst "reviewed.fds"

If an entire boundary is open, select its wall in geometry review, choose "Confirm the side is open and remove the whole wall segment", and submit the correction. A standard OBST deletion applies only to the current scene. Rerunning the same scan reuses confirmed corrections. Other scans only get an automatic removal when there is matching evidence from the wall and floor. Otherwise ScanToFDS prompts for review. Feedback is saved to source/model/review/open_boundaries.json.

When you regenerate from the same scan and geometry baseline, ScanToFDS restores saved wall removals in both the workbench and direct export. In model review, "View latest reviewed model" shows the restored wall changes.

For a door or window candidate on a solid wall, select the candidate and choose "Confirm this area is a solid wall". When you rerun the same scan after submission, ScanToFDS restores the correction at that location. ScanToFDS filters the candidate automatically when door-labeled points sit above the floor in a continuous wall and dense wall points appear below them.

In case setup, choose "Back to geometry review" to inspect or edit the model. ScanToFDS retains the case setup draft. Choose "Confirm geometry and set up the case" to continue, or "Discard these edits and return to case setup" to discard unsubmitted edits from this round. After export you can stay in case setup to save another variant or choose "Continue geometry review". Select "End session" or press Ctrl+C in the terminal to exit.

Keep each numbered case in its own folder under cases. Put accompanying photos in photos. Registration requires the COLMAP cameras.txt and images.txt files under photos/calibration. ScanToFDS stores its cache in source/.cache and review and training state in source/model/review. Keep your latest source/model/review directory when upgrading.
