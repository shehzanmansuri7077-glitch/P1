# P1 Studio 6.1.0

Run both exercises in one local browser window on Windows. The illustrated example uses fictional values. It needs no camera, model or training.

## Already using 6.0.0?

Close the old P1 command window and tab. Double-click **C:\P1\Update P1 Studio.cmd** while online. Type **Y** and press Enter to install 6.1.0. If the OpenCV check fails, type **Y** again to enable face detection. The new tab opens after that check. Use **Start P1 Studio.cmd** for later launches.

The older launcher checks only the virtual environment. If it prints an OpenCV warning, wait for P1 Studio's detector check below it. The app also checks its own OpenCV folder. No separate pip command is needed.

## Start on Windows

1. Close older P1 command windows. Keep your existing Python environment and trusted local checkpoint in place.
2. Open [Setup-P1.cmd](./Setup-P1.cmd) on GitHub, choose **Download raw file**, then run the saved file once. You can inspect it before running it. Setup contacts GitHub to retrieve the pinned app files, verifies their hashes and installs them in versioned folders under `C:\P1\P1_App`. It leaves your notebooks, data, model and earlier apps alone. Review the version and type **Y** when prompted.
3. For later starts double-click **C:\P1\Start P1 Studio.cmd**. Keep that window open. If the browser does not open automatically, use the 127.0.0.1 address printed there. Press Ctrl+C in that window to quit.
4. Wait for **Epoch 5 ready**. Choose **Camera** and **Start camera**, or **Video file** and **Choose video**. Both results use the same frame. Use **Photo** or **Single portrait** for a still photo or a manual face box. A completed video keeps the last sampled frame visible until the view is cleared or changed.

The Windows environment is expected at `C:\P1\.venv\Scripts\python.exe`. NumPy and Pillow are needed for the local server. Predictions require TensorFlow with Keras and the matching two-output grayscale checkpoint at `C:\P1\P1_private_baseline_v1\training\epoch_005.keras`. Only use a checkpoint you trust. Automatic face detection also needs OpenCV and its frontal-face cascade. P1 checks the detector by actually running it. If this fails on standard x64 Windows Python, the command window offers to install a pinned OpenCV wheel from PyPI. This optional download is about 41 MB. It checks the file hash and tests the detector before enabling it. The package lives under `C:\P1\P1_App`. It does not change the virtual environment, NumPy, TensorFlow or the model. No checkpoint, dataset, personal photos or real visit records are included.

If automatic detection is unavailable, the app opens **Manual framing**. Choose a photo, video or camera and position the box around a single face. Check the framing before interpreting the estimate. A manually selected region does not verify that it contains a face. Automatic visit counting stays paused. Expand **Enable automatic visit counts** for details on what failed. Reopen the launcher to try the optional installation again.

To try the illustrated example separately, save [index.html](./app/index.html) as a raw HTML file and open it in a browser. A standalone HTML file has no access to the local model.

## What to check

- **Task 1** uses the unrounded estimate. From 20 through 30 inclusive the exercise maps short hair to Male and long hair to Female. An unclear view prompts a check. Outside that interval it keeps the original model label. These are course conventions. Hair and appearance cannot establish gender identity.
- **Task 2** logs a visit after two consecutive matching detections. The row keeps the original age estimate and original model label from the second detection. A senior visit requires a value strictly greater than 60. Use **Save CSV** for the selected rows. Files go to `C:\P1\P1_private_visits`, with a separate sample prefix for simulated data. Save before closing or clearing.
- **Sample check**. The 24-year example has a short-hair Task 1 result of Male and an original visit label of Female. The second example is 68.5. The log should show two visits with one over 60. Change the first age from 60 to 60.01 and the senior count should go from one to two.

Use consented footage only. The app runs on the loopback interface and does not save images or video. Keep the CSV private. Camera timestamps come from the PC clock. For recorded video the time is a clip offset unless a recording start is supplied. The app uses the initial UTC offset. The viewer samples up to eight faces at a time and follows positions, without identifying people. Occlusion, movement, lighting and track loss can cause missing or repeated visits. A camera sampling gap over two seconds interrupts the session for review. Age estimates can substantially underestimate older ages. Do not use the output for eligibility or access decisions.

## Update and verify

Close P1 and open **C:\P1\Update P1 Studio.cmd** when you want to check GitHub for a new release. It verifies the repository ID and owner, then reads one commit from main. Review the displayed commit before accepting a newer version. The updater checks all three app files against the release manifest before switching versions. Previous installations remain on disk. A failed download leaves the previous selection intact. Normal starts do not contact GitHub. The optional detector download needs an internet connection.

The offline tests use artificial inputs, weights and a mock download service. They need Python with NumPy and Pillow, plus Node.js for the JavaScript tests. Run from a source checkout.

```text
python -I -B tests/check.py -v
node tests/rules.cjs
```

These checks do not measure live camera performance or model accuracy. Check your camera, actual local model, file playback and exports on the target PC.
